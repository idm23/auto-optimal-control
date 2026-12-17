"""The edge of the holdable set: how far an arc's riding is feasible."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import RidingFailedError, ShootingError
from auto_optimal_control.arcs.segments import SegmentRules

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def riding_edge(
    shoot: SegmentRules, c: int, ta: float, z: NDArray[np.float64], tb: float, rounds: int = 30,
) -> float | None:
    """The last time in ``[ta, tb]`` to which riding ``c`` from ``(ta, z)`` propagates
    (by bisection), or None if it fails at once.

    Parameters
    ----------
    shoot : SegmentRules
        How the segments are propagated.
    c : int
        The arc's id.
    ta : float
        Where the riding starts.
    z : NDArray[np.float64]
        States and costates there.
    tb : float
        The latest time tried.
    rounds : int, default 30
        Number of bisections.

    Returns
    -------
    float | None
        The time, or ``None``.
    """
    k, p = shoot.kernels, shoot.params
    z = np.asarray(z, dtype=float)[:2 * k.N_STATES]
    lo, hi = ta, tb
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        try:
            k.propagate_boundary(c, ta, z, mid, p, max_nfev=shoot.boundary_max_nfev or shoot.max_nfev,
                                 method=shoot.options.method, rtol=shoot.options.rtol,
                                 atol=shoot.options.atol)
            lo = mid
        except RuntimeError:
            hi = mid
        if hi - lo <= 1e-9 * max(1.0, abs(tb - ta)):
            break
    return lo if lo > ta else None


def pull_in_exits(shoot: "MultiArcShooting", v: NDArray[np.float64], max_rounds: int = 6) -> NDArray[np.float64] | None:
    """``v`` with boundary arcs' exits moved back to where their riding stops being
    feasible, or None if nothing moved or it still does not propagate.

    By Lemma I of ``docs/notes/structure_certificates.md`` an arc lies where its
    limits can be held, so an exit past the edge of that set is no answer's; the
    exit is pulled to just inside the edge, where Lemma J's exit row is valid.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    max_rounds : int, default 6
        The most rounds of moving an exit and propagating again.

    Returns
    -------
    NDArray[np.float64] | None
        The unknowns, or ``None``.
    """
    v = np.asarray(v, dtype=float).copy()
    exits = [shoot.layout.event_column(j) for j, (ev, i) in enumerate(shoot.events)
             if ev == "out" and shoot.arcs[i][0] == "boundary"]
    moved = False
    for _ in range(max_rounds):
        try:
            shoot.residual(v)
            return v if moved else None
        except RidingFailedError as e:
            edge = riding_edge(shoot, e.arc, e.ta, e.z, e.tb)
            hit = next((at for at in sorted(exits) if abs(v[at] - e.tb) <= 1e-9 * max(1.0, abs(e.tb))), None)
            if edge is None or hit is None:
                return None
            v[hit] = edge - 1e-6 * (edge - e.ta)
            moved = True
        except ShootingError:
            return None
    return None
