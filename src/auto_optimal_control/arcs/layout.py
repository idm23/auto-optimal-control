"""Where each arc's unknowns are, and the changes a structure's own order asks for."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.event_evaluation import evaluate_events
from auto_optimal_control.arcs.records import EdgeReachedError, ShootingError, UnpackedArc

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting


def pack_arcs(
    self: "MultiArcShooting", base: ArrayLike, arc_values: Sequence[ArrayLike],
) -> NDArray[np.float64]:
    """``v`` from :class:`SingleShooting` unknowns ``base`` and, per arc,
    ``(t_in, t_out, pi)`` for a boundary arc, ``(t_c, nu)`` for a touch,
    ``(t_in, t_out)`` for a singular arc, ``t_out`` for a joined one or
    ``t_s`` for a switch.

    Parameters
    ----------
    base : ArrayLike
        The unknowns without arcs.
    arc_values : Sequence[ArrayLike]
        The values of each arc, in the structure's order.

    Returns
    -------
    NDArray[np.float64]
        The unknowns.
    """
    parts = [np.asarray(base, dtype=float).reshape(-1)[:self.n_base]]
    for i, ((kind, _c, q), val) in enumerate(zip(self.arcs, arc_values, strict=True)):
        if kind == "boundary":
            t_in, t_out, pi = val if isinstance(val, Sequence) else np.asarray(val, dtype=float)
            pi = np.asarray(pi, dtype=float).reshape(-1)
            if pi.shape != (q,):
                raise ValueError(f"pi must have {q} entries for an order-{q} constraint")
            # An arc open at the end has no exit time; t_out is ignored.
            if i in self._started:
                parts.append(np.zeros(0) if i in self._open else np.array([t_out]))
                continue
            parts.append(np.concatenate([[t_in] if i in self._open else [t_in, t_out], pi]))
        else:
            parts.append(np.asarray(val, dtype=float).reshape(self._SIZES[kind]))
    return np.concatenate(parts)


def with_nodes(
    self: "MultiArcShooting", v: NDArray[np.float64], z_nodes: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``v`` (from :meth:`pack_arcs`, or with nodes already) with the node unknowns set.

    ``z_nodes`` is ``(n_nodes, 2 n)``, in time order; by default each node
    takes the value a forward sweep from ``v`` reaches there.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    z_nodes : NDArray[np.float64] | None, default None
        The nodes' states and costates.

    Returns
    -------
    NDArray[np.float64]
        The unknowns.
    """
    v = np.asarray(v, dtype=float).reshape(-1)[:self.n_arcs_end]
    full = np.concatenate([v, np.zeros(self.n_nodes * 2 * self.kernels.N_STATES)])
    if not self.n_nodes:
        return full
    if z_nodes is None:
        self._filling = []
        try:
            evaluate_events(self, full, False)
            z_nodes = np.array(self._filling)
        finally:
            self._filling = None
    full[self.n_arcs_end:] = np.asarray(z_nodes, dtype=float).reshape(-1)
    return full


def nodes_of(self: "MultiArcShooting", v: NDArray[np.float64]) -> NDArray[np.float64]:
    """The node values ``(n_nodes, 2 n)`` in ``v``.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    NDArray[np.float64]
        The nodes' states and costates, a row each.
    """
    return np.asarray(v, dtype=float)[self.n_arcs_end:].reshape(self.n_nodes, -1)


def unpack_arcs(self: "MultiArcShooting", v: ArrayLike) -> list[UnpackedArc]:
    """Per arc, ``(t_in, t_out, pi)``, ``(t_c, nu)``, ``(t_in, t_out)``, or
    ``t_out`` (joined singular) or ``t_s`` (switch).

    Parameters
    ----------
    v : ArrayLike
        The unknowns.

    Returns
    -------
    list[UnpackedArc]
        The values of each arc, in the structure's order.
    """
    v = np.asarray(v, dtype=float).reshape(-1)
    out: list[UnpackedArc] = []
    for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices, strict=True)):
        w = v[sl]
        if kind == "boundary" and i in self._started:
            out.append((self.t0, np.nan if i in self._open else w[0], np.zeros(self.arcs[i][2])))
        elif kind == "boundary" and i in self._open:
            out.append((w[0], np.nan, w[1:].copy()))
        elif kind == "boundary":
            out.append((w[0], w[1], w[2:].copy()))
        elif kind in ("switch", "singular_joined"):
            out.append(w[0])
        else:
            out.append((w[0], w[1]))
    return out


def event_times(self: "MultiArcShooting", v: NDArray[np.float64]) -> list[float]:
    """The junction times of ``v`` in the order of ``self.events``.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    list[float]
        The times.
    """
    v = np.asarray(v, dtype=float)
    out = []
    for ev, i in self.events:
        w = v[self._arc_slices[i]]
        at = (0 if i in self._started else 1) if ev == "out" else 0
        out.append(float(w[at]))
    return out


def in_order(self: "MultiArcShooting", v: NDArray[np.float64], tol: float = 0.0) -> bool:
    """Whether ``v``'s junctions come in the order of the structure (with
    :attr:`backward_segments` the residual is defined either way), up to ``tol``
    of ``T``: junctions closer than that are coincident, in either order.

    Parameters
    ----------
    v : NDArray[np.float64]
        The unknowns.
    tol : float, default 0.0
        How far, as a part of the duration, two junctions may cross.

    Returns
    -------
    bool
        Whether they do.
    """
    _x0, _lam0, _nu, tf = self.unpack(v)
    times = [self.t0, *self.event_times(v), tf]
    slack = tol * (tf - self.t0)
    return all(b >= a - slack for a, b in pairwise(times))


def arc_id(self: "MultiArcShooting", active: AbstractSet[int]) -> int | None:
    """The kernels' arc id for the set of constraints ``active`` (None: free).

    Parameters
    ----------
    active : AbstractSet[int]
        The constraints ridden.

    Returns
    -------
    int | None
        The id, or ``None``.
    """
    if not active:
        return None
    if len(active) == 1:
        return next(iter(active))
    return self.kernels.boundary_set(sorted(active))


def riding_edge(
    self: "MultiArcShooting", c: int, ta: float, z: NDArray[np.float64], tb: float, rounds: int = 30,
) -> float | None:
    """The last time in ``[ta, tb]`` to which riding ``c`` from ``(ta, z)`` propagates
    (by bisection), or None if it fails at once.

    Parameters
    ----------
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
    k, p = self.kernels, self.params
    z = np.asarray(z, dtype=float)[:2 * k.N_STATES]
    lo, hi = ta, tb
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        try:
            k.propagate_boundary(c, ta, z, mid, p, max_nfev=self.boundary_max_nfev or self.max_nfev,
                                 method=self.options.method, rtol=self.options.rtol,
                                 atol=self.options.atol)
            lo = mid
        except RuntimeError:
            hi = mid
        if hi - lo <= 1e-9 * max(1.0, abs(tb - ta)):
            break
    return lo if lo > ta else None


def pull_in_exits(self: "MultiArcShooting", v: NDArray[np.float64], max_rounds: int = 6) -> NDArray[np.float64] | None:
    """``v`` with boundary arcs' exits moved back to where their riding stops being
    feasible, or None if nothing moved or it still does not propagate.

    By Lemma I of ``docs/notes/structure_certificates.md`` an arc lies where its
    limits can be held, so an exit past the edge of that set is no answer's; the
    exit is pulled to just inside the edge, where Lemma J's exit row is valid.

    Parameters
    ----------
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
    moved = False
    self._find_edges = True
    try:
        for _ in range(max_rounds):
            try:
                self.residual(v)
                return v if moved else None
            except EdgeReachedError as e:
                span = max(1.0, abs(e.tb))
                hit = None
                for i, ((kind, _, _), sl) in enumerate(zip(self.arcs, self._arc_slices, strict=True)):
                    if kind != "boundary" or i in self._open:
                        continue
                    at = sl.start if i in self._started else sl.start + 1
                    if abs(v[at] - e.tb) <= 1e-9 * span:
                        hit = at
                        break
                if hit is None:
                    return None
                v[hit] = e.t_edge - 1e-6 * (e.t_edge - e.ta)
                moved = True
            except ShootingError:
                return None
        return None
    finally:
        self._find_edges = False
