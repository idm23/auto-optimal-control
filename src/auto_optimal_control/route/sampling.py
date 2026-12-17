"""A solution of the route sampled: its limits along each segment, violations and densities."""

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcTrajectory, KernelsAt, Segment
from auto_optimal_control.arcs.segments import free_arc, sample_segment
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Tolerances
    from auto_optimal_control.route.solver import Configured, Limits


def free_samples(
    solver: "Configured", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int = 801,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``[(t, g, active)]`` sampled on every segment of ``shoot`` at ``v``:
    free arcs (``active`` empty) and boundary arcs (the limits ridden).

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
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
        chains = shoot.closed_chains()
        if chains is not None:
            # R23 (Lemma T): the free arc's closed form at the samples.
            t = np.linspace(shoot.t0, tf, n_points)
            z, _ = chains.sample(shoot.t0, z0, t, shoot.params)
            return [(t, k.constraint_batch(t, z, shoot.params), ())]
        tr = k.trajectory(shoot.t0, z0, tf, shoot.params,
                          n_points=n_points, constraint_events=False, rtol=solver.options.rtol,
                          atol=solver.options.atol)
        return [(tr.t, tr.g, ())]
    if solver.settings.one_sampling:
        # The trajectory that R25's densities sample (memoized), split where the arc
        # changes: one integration of the solution serves both checks.
        return samples_of(shoot.trajectory(v, n_points))
    key = shoot.memo_key(v, n_points, (solver.options.rtol, solver.options.atol))
    return list(shoot.memoized("free_samples", key,
                               lambda: sample_segments(solver.options, shoot, v, n_points)))


def samples_of(
    tr: ArcTrajectory,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``sampling.free_samples`` from a trajectory: its runs of one arc, each with the limits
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
    tolerances: "Tolerances", shoot: MultiArcShooting, v: NDArray[np.float64], n_points: int,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]]:
    """``sampling.free_samples`` for a multi-arc structure, without reuse.

    Parameters
    ----------
    tolerances : Tolerances
        Tolerances of the integration.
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
    segs = shoot.evaluate(v).segments
    span = segs[-1].t_end - shoot.t0
    out = []
    for seg in segs:
        sample = segment_sample(tolerances, shoot, seg, max(int(n_points * (seg.t_end - seg.t_start) / span), 3))
        if sample is not None:
            out.append(sample)
    return out


def densities(
    limits: "Limits", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], n_points: int=801,
) -> list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]]:
    """Per order-1 boundary arc, its measure's density along it:
    ``[(c, t, eta, rise, mu_max)]``, with ``eta = -dmu/dt`` at the samples ``t`` on
    the arc, exact from the multiplier's generated gradient on the riding flow
    (Lemma H: ``mu(t) = int_t^{t_out} eta``),
    and ``rise`` the largest rise of ``mu`` along it (0 when ``eta >= 0``).

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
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
    arcs, values = arc_values.arcs_of(shoot, v)
    tr = shoot.trajectory(v, n_points)
    out = []
    for (kind, c), val in zip(arcs, values, strict=True):
        if kind != "boundary" or limits.CONSTRAINT_ORDERS[c] != 1:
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
    tolerances: "Tolerances", at: KernelsAt, seg: Segment, m: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]] | None:
    """``(t, g, active)`` at ``m`` points of one segment of a multi-arc evaluation (None
    for a singular arc), as :func:`sample_segments` samples it.

    Parameters
    ----------
    tolerances : Tolerances
        Tolerances of the integration.
    at : KernelsAt
        The kernels and the parameters.
    seg : Segment
        The segment.
    m : int
        Number of samples.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]] | None
        The times, the limits' values and the limits ridden; or ``None``.
    """
    k, (kind, aid, ta, tb, za, held, _) = at.kernels, seg
    if kind is None:
        tr = k.trajectory(ta, za, tb, at.params, n_points=m, constraint_events=False,
                          arc=free_arc(at, ta, za, held or {}), frozen=sorted(held or {}),
                          rtol=tolerances.rtol, atol=tolerances.atol)
        return tr.t, tr.g, ()
    if kind == "boundary":
        assert aid is not None, "a boundary segment names its limit"
        ts, zs = sample_segment(k.BoundaryDynamics(aid, at.params), ta, tb, za, m,
                                method="DOP853", rtol=tolerances.rtol,
                                atol=tolerances.atol)
        g = np.array([k.constraint(ti, zi, at.params)
                      for ti, zi in zip(ts, zs, strict=True)]).reshape(len(ts), -1)
        return ts, g, tuple(k.arc_constraints(aid))
    return None


def free_violations(
    solver: "Configured",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    scale: NDArray[np.float64],
    floor: float | None = None,
) -> list[tuple[int, np.float64, np.float64, float]]:
    """``[(c, start, end, peak)]``: where each limit is violated while it is not ridden
    (by more than ``floor``, by default 1e-6 of its scale).

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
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
    for t, g, active in free_samples(solver, shoot, v):
        for c in range(solver.family.nc):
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
