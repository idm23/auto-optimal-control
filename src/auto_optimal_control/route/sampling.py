"""A solution of the route sampled: its limits along each segment, violations and densities."""

from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcTrajectory
from auto_optimal_control.arcs.segments import sample_segment
from auto_optimal_control.arcs.single import SingleShooting

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy


def free_samples(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int = 801,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``[(t, g, active)]`` sampled on every segment of ``shoot`` at ``v``:
    free arcs (``active`` empty) and boundary arcs (the limits ridden).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 801
        Number of samples.

    Returns
    -------
    list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]
        The times, the limits' values and the limits ridden, per segment.
    """

    k = shoot.kernels
    if not isinstance(shoot, MultiArcShooting):
        x0, lam0, _, tf = shoot.unpack(v)
        z0 = np.concatenate([x0, lam0])
        chains = shoot._closed_chains()
        if chains is not None:
            # R23 (Lemma T): the free arc's closed form at the samples.
            t = np.linspace(shoot.t0, tf, n_points)
            z, _ = chains.sample(shoot.t0, z0, t, shoot.params)
            return [(t, k.constraint_batch(t, z, shoot.params), ())]
        tr = k.trajectory(shoot.t0, z0, tf, shoot.params,
                          n_points=n_points, constraint_events=False, rtol=self.options.rtol,
                          atol=self.options.atol)
        return [(tr.t, tr.g, ())]
    if getattr(self, "one_sampling", False):
        # The trajectory that R25's densities sample (memoized), split where the arc
        # changes: one integration of the solution serves both checks.
        return self._samples_of(shoot.trajectory(v, n_points))
    key = shoot.memo_key(v, n_points, (self.options.rtol, self.options.atol))
    return list(shoot.memoized("free_samples", key,
                               lambda: self._sample_segments(shoot, v, n_points)))


def samples_of(
    tr: ArcTrajectory,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``_free_samples`` from a trajectory: its runs of one arc, each with the limits
    it rides (none on a free arc).

    Parameters
    ----------
    tr : ArcTrajectory
        The sampled extremal.

    Returns
    -------
    list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]
        The times, the limits' values and the limits ridden, per segment.
    """
    a_mat, act = tr.arc, tr.active
    cuts = [0] + [i for i in range(1, len(a_mat)) if a_mat[i] != a_mat[i - 1]] + [len(a_mat)]
    out = []
    for a, b in pairwise(cuts):
        active = tuple(int(c) for c in np.flatnonzero(act[a])) if a_mat[a] >= 0 else ()
        out.append((tr.t[a:b], tr.g[a:b], active))
    return out


def sample_segments(
    self: "Homotopy", shoot: MultiArcShooting, v: NDArray[np.float64], n_points: int,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``_free_samples`` for a multi-arc structure, without reuse.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int
        Number of samples.

    Returns
    -------
    list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]
        The times, the limits' values and the limits ridden, per segment.
    """
    _, _, segs = shoot._evaluate(np.asarray(v, dtype=float), jac=False)
    span = segs[-1][3] - shoot.t0
    out = []
    for kind, aid, ta, tb, za, flags, _ in segs:
        sample = self._segment_sample(shoot, kind, aid, ta, tb, za, flags,
                                      max(int(n_points * (tb - ta) / span), 3))
        if sample is not None:
            out.append(sample)
    return out


def densities(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int=801,
) -> list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]]:
    """Per order-1 boundary arc, its measure's density along it:
    ``[(c, t, eta, rise, mu_max)]``, with ``eta = -dmu/dt`` at the samples ``t`` on
    the arc, exact from the multiplier's generated gradient on the riding flow
    (Lemma H: ``mu(t) = int_t^{t_out} eta``),
    and ``rise`` the largest rise of ``mu`` along it (0 when ``eta >= 0``).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 801
        Number of samples.

    Returns
    -------
    list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]]
        The limit, the times, the density, the rise and the largest multiplier, per arc.
    """
    if not isinstance(shoot, MultiArcShooting):
        return []
    k, p = shoot.kernels, shoot.params
    arcs, values = self._arcs_of(shoot, v)
    tr = shoot.trajectory(v, n_points)
    out = []
    for (kind, c), val in zip(arcs, values, strict=True):
        if kind != "boundary" or self.kr.CONSTRAINT_ORDERS[c] != 1:
            continue
        on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
        if len(on) < 3:
            continue
        mu, eta = np.empty(len(on)), np.empty(len(on))
        arc_ids = tr.arc[on]
        for aid in np.unique(arc_ids):
            sel = arc_ids == aid
            rows = on[sel]
            m = k.boundary_multiplier_batch(int(aid), tr.t[rows], tr.z[rows], p)
            col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(int(aid))).index(c)
            mu[sel] = m[:, col]
            # eta = -dmu/dt along the riding flow, exactly: the multiplier's own
            # gradient (generated with it) on the arc's dynamics.
            eta[sel] = -k.boundary_multiplier_rate_batch(int(aid), tr.t[rows], tr.z[rows],
                                                         p)[:, col]
        t = tr.t[on]
        dt = np.diff(t)
        keep = dt > 0
        # The rise of the continuous part of mu: a jump between two samples at one
        # time (another limit's junction) is not the density's doing.
        cont = np.concatenate([[0.0], np.cumsum(np.diff(mu)[keep])])
        rise = float(np.max(cont - np.minimum.accumulate(cont)))
        first = np.concatenate([[True], keep])       # one sample per time
        out.append((c, t[first], eta[first], rise, float(np.abs(mu).max())))
    return out


def segment_sample(
    self: "Homotopy", shoot: MultiArcShooting, kind: str | None, aid: int | None, ta: float, tb: float,
    za: NDArray[np.float64], flags: Mapping[int, int] | None, m: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]] | None:
    """``(t, g, active)`` at ``m`` points of one segment of a multi-arc evaluation (None
    for a singular arc), as :meth:`_sample_segments` samples it.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    kind : str | None
        Kind of the segment's arc, ``None`` if free.
    aid : int | None
        The arc's id.
    ta : float
        Start time.
    tb : float
        End time.
    za : NDArray[np.float64]
        States and costates at the start.
    flags : Mapping[int, int] | None
        The bound each held control is at.
    m : int
        Number of samples.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]] | None
        The times, the limits' values and the limits ridden; or ``None``.
    """
    k = shoot.kernels
    if kind is None:
        tr = k.trajectory(ta, za, tb, shoot.params, n_points=m, constraint_events=False,
                          arc=shoot._free_arc(ta, za, flags or {}), frozen=sorted(flags or {}),
                          rtol=self.options.rtol, atol=self.options.atol)
        return tr.t, tr.g, ()
    if kind == "boundary":
        assert aid is not None, "a boundary segment names its limit"
        ts, zs = sample_segment(k.BoundaryDynamics(aid, shoot.params), ta, tb, za, m,
                                method="DOP853", rtol=self.options.rtol,
                                atol=self.options.atol)
        g = np.array([k.constraint(ti, zi, shoot.params)
                      for ti, zi in zip(ts, zs, strict=True)]).reshape(len(ts), -1)
        return ts, g, tuple(k.arc_constraints(aid))
    return None


def free_violations(
    self: "Homotopy",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    scale: NDArray[np.float64],
    floor: float | None = None,
) -> list[tuple[int, np.float64, np.float64, float]]:
    """``[(c, start, end, peak)]``: where each limit is violated while it is not ridden
    (by more than ``floor``, by default 1e-6 of its scale).

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    scale : NDArray[np.float64]
        Scale of each limit.
    floor : float | None, default None
        The least violation that counts.

    Returns
    -------
    list[tuple[int, np.float64, np.float64, float]]
        The limit, the start, the end and the peak of each violation.
    """
    out = []
    for t, g, active in self._free_samples(shoot, v):
        for c in range(self.nc):
            if c in active:
                continue
            # Above rounding at tangential junctions.
            bad = g[:, c] > (1e-6 * scale[c] if floor is None else floor)
            if not bad.any():
                continue
            idx = np.flatnonzero(bad)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                a, b = run[0], run[-1]
                # Widen to the neighbouring samples, where g was still <= 0.
                ta, tb = t[max(a - 1, 0)], t[min(b + 1, len(t) - 1)]
                out.append((c, ta, tb, float(g[run, c].max())))
    # One violation can run across a junction of other limits: it is one, not two.
    merged = []
    for c, ta, tb, peak in sorted(out, key=lambda v: (v[0], v[1])):
        if merged and merged[-1][0] == c and ta <= merged[-1][2]:
            merged[-1] = (c, merged[-1][1], max(tb, merged[-1][2]), max(peak, merged[-1][3]))
        else:
            merged.append((c, ta, tb, peak))
    return merged
