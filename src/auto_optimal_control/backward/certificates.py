"""Checking a generated extremal: violations, multiplier signs, conjugate points."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Segment, ShootingError
from auto_optimal_control.arcs.segments import free_arc
from auto_optimal_control.backward.records import Arc, Checks, Extremal, RejectedError, null_space
from auto_optimal_control.kernels.kernel_types import ArcFailure

if TYPE_CHECKING:
    from auto_optimal_control.generation import ExtremalGenerator


def state_at(self: "ExtremalGenerator", shoot: MultiArcShooting, seg: Segment, t: float) -> NDArray[np.float64]:
    """The states and costates at a time within a segment, integrated from its start.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    seg : Segment
        The segment.
    t : float
        Time.

    Returns
    -------
    NDArray[np.float64]
        The states and costates.
    """
    k, p = self.kernels, self.params
    kind, aid, ta, _tb, za, flags, _ = seg
    if t <= ta:
        return za
    if kind is None:
        held = flags or {}
        arc = free_arc(shoot, ta, za, held)
        r = k.propagate(ta, za, t, p, constraint_events=False, arc=arc,
                        frozen=sorted(held), rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
    else:
        assert aid is not None, "a boundary segment names its arc"
        r = k.propagate_boundary(aid, ta, za, t, p,
                                 rtol=self.options.rtol, atol=self.options.atol, max_nfev=self.max_nfev)
    if isinstance(r, ArcFailure):
        raise ShootingError(f"propagation failed with status {int(r.reason)}")
    return r.z


def violations(
    self: "ExtremalGenerator", shoot: MultiArcShooting, v: NDArray[np.float64], segs: Sequence[Segment],
) -> tuple[int, np.float64, float, float, np.float64] | None:
    """``(c, t_start, t_end, peak)`` of the earliest violated limit off its arcs, or None.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        Its unknowns.
    segs : Sequence[Segment]
        Its segments, as integrated.

    Returns
    -------
    tuple[int, np.float64, float, float, np.float64] | None
        The limit, the violation's start and end, and its peak; or ``None``.
    """
    k = self.kernels
    tr = shoot.trajectory(v, self.n_points)
    t, g, active = tr.t, tr.g, tr.active
    tol_g = 1e-9 * np.maximum(1.0, np.max(np.abs(g), axis=0))
    found = []
    for c in range(k.N_CONSTRAINTS):
        off = ~active[:, c]
        gc = np.where(off, g[:, c], -np.inf)
        # Local peaks off the arcs, refined to their exact height.
        idx = [i for i in range(1, len(t) - 1)
               if off[i] and gc[i] >= gc[i - 1] and gc[i] >= gc[i + 1]
               and gc[i] > -1e-3 * max(1.0, abs(gc[i]))]
        for i in idx:
            peak, tp = self._refine_peak(shoot, segs, c, t[i - 1], t[i + 1], gc[i], t[i])
            if peak > tol_g[c]:
                lo, hi = i, i
                while lo > 0 and off[lo - 1] and g[lo - 1, c] > 0:
                    lo -= 1
                while hi < len(t) - 1 and off[hi + 1] and g[hi + 1, c] > 0:
                    hi += 1
                a, b = t[max(lo - 1, 0)], t[min(hi + 1, len(t) - 1)]
                found.append((a, c, a, b, peak, tp))
        if off[0] and g[0, c] > tol_g[c]:
            raise RejectedError("violated at the start", k.CONSTRAINT_NAMES[c])
        if off[-1] and g[-1, c] > tol_g[c]:
            # Still violated at the end: the motion ends on an arc of c.
            lo = len(t) - 1
            while lo > 0 and off[lo - 1] and g[lo - 1, c] > 0:
                lo -= 1
            found.append((t[max(lo - 1, 0)], c, t[max(lo - 1, 0)], np.nan, g[-1, c], t[-1]))
    if not found:
        return None
    found.sort()
    _, c, a, b, peak, tp = found[0]
    return c, a, b, peak, tp


def negative_multiplier(
    self: "ExtremalGenerator",
    shoot: MultiArcShooting,
    v: NDArray[np.float64],
    arcs: Sequence[Arc],
    order: Sequence[int],
) -> tuple[int, np.float64] | None:
    """``(arc index, t)``: the first arc whose ``mu`` falls below zero, and where it
    crosses zero (the arc must end there), or None.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        Its unknowns.
    arcs : Sequence[Arc]
        The arcs ``(c, t_in, t_out, pi)``.
    order : Sequence[int]
        The arcs' order in the shooting problem.

    Returns
    -------
    tuple[int, np.float64] | None
        The arc's index and the time, or ``None``.
    """
    k, p = self.kernels, self.params
    tr = shoot.trajectory(v, self.n_points)
    worst = None
    for _pos, i in enumerate(order):
        c = arcs[i][0]
        on = np.flatnonzero(tr.active[:, c])
        if not len(on):
            continue
        ts, mus = [], []
        for j in on:
            aid = tr.arc[j]
            m_ = np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))
            ts.append(tr.t[j])
            mus.append(float(m_[list(k.arc_constraints(aid)).index(c)]))
        ts, mus = np.array(ts), np.array(mus)
        scale = max(1e-12, float(np.max(np.abs(mus))))
        neg = np.flatnonzero(mus < -1e-8 * scale)
        # Only inside the arc: the exit's own mu = 0 is not a break.
        neg = [j for j in neg if ts[j] < (arcs[i][2] if not np.isnan(arcs[i][2]) else np.inf)
               - 1e-9 * (ts[-1] - ts[0] + 1e-300)]
        if not neg:
            continue
        j = neg[0]
        t_zero = ts[j - 1] + (ts[j] - ts[j - 1]) * mus[j - 1] / (mus[j - 1] - mus[j]) \
            if j > 0 else ts[0]
        if worst is None or t_zero < worst[1]:
            worst = (i, t_zero)
    return worst


def refine_peak(
    self: "ExtremalGenerator",
    shoot: MultiArcShooting,
    segs: Sequence[Segment],
    c: int,
    ta: float,
    tb: float,
    g_mid: float,
    t_mid: float,
) -> tuple[float, np.float64]:
    """The largest ``g_c`` on ``[ta, tb]`` by golden section on exact states.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    segs : Sequence[Segment]
        Its segments, as integrated.
    c : int
        Index of the limit.
    ta : float
        Start of the interval.
    tb : float
        Its end.
    g_mid : float
        The largest sampled value.
    t_mid : float
        Its time.

    Returns
    -------
    tuple[float, np.float64]
        The peak and its time.
    """
    k, p = self.kernels, self.params

    def seg_of(tt: float) -> Segment:
        for s in segs:
            if s[2] <= tt <= s[3]:
                return s
        return segs[-1]

    def g_at(tt: float) -> float:
        s = seg_of(tt)
        return float(k.constraint(tt, self._state_at(shoot, s, tt), p)[c])

    phi = (np.sqrt(5) - 1) / 2
    a, b = ta, tb
    x1, x2 = b - phi * (b - a), a + phi * (b - a)
    f1, f2 = g_at(x1), g_at(x2)
    for _ in range(40):
        if b - a < 1e-12 * max(1.0, abs(b)):
            break
        if f1 > f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - phi * (b - a)
            f1 = g_at(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + phi * (b - a)
            f2 = g_at(x2)
    best = max((f1, x1), (f2, x2), (g_mid, t_mid))
    return best


def shooting_of(self: "ExtremalGenerator", ext: Extremal) -> tuple[MultiArcShooting, NDArray[np.float64]]:
    """``(MultiArcShooting, v)`` of an extremal, on this generator's problem.

    Parameters
    ----------
    ext : Extremal
        The extremal.

    Returns
    -------
    tuple[MultiArcShooting, NDArray[np.float64]]
        The shooting problem and its unknowns.
    """
    arcs = [(c, a, b, pi) for (c, (a, b, pi)) in
            zip([c for e, c in ext.arcs if e == "enter"], ext.values, strict=True)]
    shoot, order = self._shooting(ext.x0, sorted(arcs, key=lambda a: a[1]))
    arcs_sorted = sorted(arcs, key=lambda a: a[1])
    return shoot, self._pack(shoot, order, ext.lam0, arcs_sorted, ext.tf)


def check(self: "ExtremalGenerator", ext: Extremal, n_points: int | None = None) -> Checks:
    """What a solution must satisfy beyond its junction rows.

    ``violation``: the largest ``g`` off its arcs; ``multiplier_min``: the
    smallest ``mu`` on them (``>= 0``); ``pi_min``: the smallest jump
    (``>= 0``); ``bound_violation``: how far a riding control leaves its
    bounds; ``hamiltonian``: the spread of ``H`` along the motion (zero
    when the final time is free).

    Parameters
    ----------
    ext : Extremal
        The extremal.
    n_points : int | None, default None
        Samples of the motion (default: 401).

    Returns
    -------
    Checks
        The checks' values.
    """
    shoot, v = self.shooting_of(ext)
    d = shoot.diagnostics(v, n_points or 401)
    mus = [lo for lo, _ in d.boundary_mu]
    pis = [float(np.min(pi)) for pi in d.boundary_pi]
    tr = shoot.trajectory(v, n_points or 401)
    k, p = self.kernels, self.params
    h = []
    for ti, zi, aid in zip(tr.t, tr.z, tr.arc, strict=True):
        h.append(k.hamiltonian(ti, zi, p) if aid < 0 else k.boundary_hamiltonian(aid, ti, zi, p))
    return Checks(violation=float(np.max(d.free_arc_violation, initial=0.0)),
                  multiplier_min=float(min(mus, default=0.0)),
                  pi_min=float(min(pis, default=0.0)),
                  bound_violation=float(max(d.boundary_bound_violation, default=0.0)),
                  hamiltonian=float(np.ptp(h)) if h else 0.0)


def conjugate_points(
    self: "ExtremalGenerator", ext: Extremal, n_times: int = 12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Signs of ``det dx(t)/d(lam0, t)`` along the free arc after the last junction.

    Along an extremal family the map from the costates (on ``H = 0``,
    with ``t`` when the final time is free) to the state reached is
    nonsingular until a conjugate point, where its determinant changes
    sign: past it the extremal is no longer even locally optimal. The
    junction conditions are held (the family keeps the structure).
    Returns ``(times, signs)``; a valid sample has one sign throughout.

    Parameters
    ----------
    ext : Extremal
        The extremal.
    n_times : int, default 12
        Number of samples.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The times and the signs.
    """
    n = self.kernels.N_STATES
    if not self.free_time:
        raise NotImplementedError("conjugate points are checked for a free final time")
    if not self.regular:
        # With a bang-bang control the state reached does not move with lam0 until a
        # switch moves: the determinant is zero there, and the test needs another form.
        raise NotImplementedError("conjugate points are checked when H is regular")
    enters = [c for e, c in ext.arcs if e == "enter"]
    arcs = sorted([(c, a, b, pi) for c, (a, b, pi) in zip(enters, ext.values, strict=True)],
                  key=lambda a: a[1])
    if any(np.isnan(a[2]) for a in arcs):
        return np.zeros(0), np.zeros(0)      # it ends on an arc: no free arc after it
    start = max([a[2] for a in arcs], default=self.t0)
    times = np.linspace(start + (ext.tf - start) / n_times, ext.tf, n_times)
    signs = []
    for t in times:
        shoot, order = self._shooting(ext.x0, arcs)
        _res, jrows, v, _ = self._rows(shoot, order, ext.x0, ext.lam0, arcs, t)
        assert jrows is not None, "the rows' Jacobian, with jac=True"
        _, jac = shoot.residual_jacobian(v)
        # dx(t)/dv: the terminal state rows of the residual are x(tf) - x_f.
        cols = shoot.n_free + np.arange(n)
        dx = np.zeros((n, n + 3 * len(arcs)))
        dx[:, :n] = jac[:n, cols]
        for pos, i in enumerate(order):
            dx[:, self._arc_columns(n, i, arcs[i])] = jac[:n, shoot.layout.slices[pos]]
        null = null_space(jrows) if jrows.shape[0] else np.eye(jrows.shape[1])
        m = dx @ null
        if self.free_time:
            zt = shoot.evaluate(v).segments[-1].flow
            m = np.hstack([m, zt.dz_dt1[:n, None]])
        sign, _ = np.linalg.slogdet(m) if m.shape[0] == m.shape[1] else (np.nan, 0)
        signs.append(sign)
    return times, np.array(signs)
