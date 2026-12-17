"""Touch points: which become arcs, and which an arc absorbs."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values
from auto_optimal_control.route.results import Structure

if TYPE_CHECKING:
    pass
    from auto_optimal_control.route.diagnostics import Diagnostics
    from auto_optimal_control.route.solver import Limits


def absorb_touches(
    diagnostics: "Diagnostics",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
) -> tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]:
    """Rule R66 (Lemma IT): a touch point of a limit that lies on an arc of that limit
    (its closure) is no event of its own: its two conditions hold identically there
    and its jump only shifts the arc's multiplier. It joins the arc, its jump ``nu``
    carried to the entry: ``pi_1 += nu`` and, at order 2, ``pi_2 += nu (t_c - t_in)``
    (E4's shift). An arc ridden from the start has no entry jump and keeps it.

    Parameters
    ----------
    diagnostics : Diagnostics
        Where the rules that act are counted.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.

    Returns
    -------
    tuple[list[tuple[str, int]], list[Sequence[float | NDArray[np.float64]]]]
        The structure and its values.
    """
    spans = [(i, c, float(val[0]), float(val[1])) for i, ((kind, c), val)
             in enumerate(zip(arcs, values, strict=True)) if kind == "boundary"]
    drop = {}
    for i, ((kind, c), val) in enumerate(zip(arcs, values, strict=True)):
        if kind != "touch":
            continue
        t = float(val[0])
        for j, cj, a, b in spans:
            if cj == c and np.isfinite(a) and a <= t <= b:
                drop[i] = j
                break
    if not drop:
        return list(arcs), list(values)
    diagnostics.fired("R66")
    values = list(values)
    for i, j in drop.items():
        a, b, pi = values[j]
        pi = np.atleast_1d(np.array(pi, dtype=float, copy=True))
        nu = float(np.ravel(values[i][1])[0])
        pi[0] += nu
        if pi.size > 1:
            pi[1] += nu * (float(values[i][0]) - a)
        values[j] = (a, b, pi)
    keep = [i for i in range(len(arcs)) if i not in drop]
    return [arcs[i] for i in keep], [values[i] for i in keep]


def touch_arcs(
    limits: "Limits",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    widths: Sequence[float] = (1e-4, 1e-3, 1e-2),
) -> list[Structure]:
    """Rule R20: the structure with each order-1 touch point made a boundary arc
    centred on it, carrying its jump, for each relative width in ``widths``.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    widths : Sequence[float], default (0.0001, 0.001, 0.01)
        Widths to try, relative to the duration.

    Returns
    -------
    list[Structure]
        One structure per width.
    """
    if not isinstance(shoot, MultiArcShooting):
        return []
    arcs, values = arc_values.arcs_of(shoot, v)
    return touches_as_arcs(limits, arcs, values, shoot.unpack(v)[3] - shoot.t0, widths)


def touches_as_arcs(
    limits: "Limits",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
    duration: float,
    widths: Sequence[float] = (1e-4, 1e-3, 1e-2),
) -> list[Structure]:
    """Rule R20's conversion of the structure ``(arcs, values)`` (of duration ``T``).

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.
    duration : float
        The motion's duration.
    widths : Sequence[float], default (0.0001, 0.001, 0.01)
        Widths to try, relative to the duration.

    Returns
    -------
    list[Structure]
        One structure per width.
    """
    if not any(k_ == "touch" and limits.CONSTRAINT_ORDERS[c] == 1 for k_, c in arcs):
        return []
    out = []
    for rel in widths:
        new_v = []
        for (kind, c), val in zip(arcs, values, strict=True):
            if kind == "touch" and limits.CONSTRAINT_ORDERS[c] == 1:
                w = 0.5 * rel * duration
                new_v.append((float(val[0]) - w, float(val[0]) + w, np.array([float(val[1])])))
            else:
                new_v.append(tuple(val))
        new_a = [("boundary", c) if kind == "touch" and limits.CONSTRAINT_ORDERS[c] == 1
                 else (kind, c) for kind, c in arcs]
        out.append((new_a, new_v))
    return out


def touch_curvatures(
    limits: "Limits", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], rel: float = 1e-3,
) -> dict[int, float]:
    """Rule R35: the order-2 touch points of ``v`` whose limit is convex there,
    ``{arc index: g''}``. At order 2 the control does not enter ``g'``, so
    ``g'' = grad(g') . (f0 + G u)`` is exact at a state: it is taken at the samples
    on either side of the touch (the control is continuous there) and averaged. A
    curvature counts when it exceeds ``rel`` times the largest ``|g'|`` over ``T``
    (``g''``'s own scale). The trajectory is R5's (801 points), so a route step
    samples ``v`` once for both.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    rel : float, default 0.001
        Least curvature that counts, relative to its scale.

    Returns
    -------
    dict[int, float]
        The curvatures by arc.
    """
    if not isinstance(shoot, MultiArcShooting):
        return {}
    arcs, values = arc_values.arcs_of(shoot, v)
    touches = [i for i, (kind, c) in enumerate(arcs)
               if kind == "touch" and limits.CONSTRAINT_ORDERS[c] == 2]
    if not touches:
        return {}
    from auto_optimal_control.symbolic.lemmas import LimitObjects
    try:
        obj = LimitObjects(shoot.kernels, shoot.params)
        tr = shoot.trajectory(v, n_points=801)
    except Exception:
        return {}
    duration = shoot.unpack(v)[3] - shoot.t0
    ts, zs, us = np.asarray(tr.t), tr.z, np.asarray(tr.u, dtype=float)
    out = {}
    for i in touches:
        c, tc = arcs[i][1], float(values[i][0])
        before = np.flatnonzero(ts <= tc)
        after = np.flatnonzero(ts >= tc)
        if not len(before) or not len(after):
            continue
        m0, m1 = before[-1], after[0]
        g2 = 0.5 * (obj.curvature(c, float(ts[m0]), zs[m0], us[m0])
                    + obj.curvature(c, float(ts[m1]), zs[m1], us[m1]))
        reach = max(abs(obj.rate_parts(c, float(ts[m]), zs[m])[1])
                    for m in range(0, len(ts), max(1, len(ts) // 200)))
        if g2 > rel * max(reach, 1e-300) / duration:
            out[i] = g2
    return out
