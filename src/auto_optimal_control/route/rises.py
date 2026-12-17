"""Where an arc's multiplier rises, and whether a split put it right."""

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcTrajectory
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, junctions, sampling
from auto_optimal_control.route.constants import FAILURES

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Limits, Solving


def rise_report(limits: "Limits", shoot: MultiArcShooting, v: NDArray[np.float64], n_points: int=4001) -> str:
    """Where each order-1 arc's multiplier rises most: its window and the junctions
    nearest it (a diagnostic of R103).

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    n_points : int, default 4001
        Number of samples.

    Returns
    -------
    str
        The text.
    """
    k, p = shoot.kernels, shoot.params
    arcs, values = arc_values.arcs_of(shoot, v)
    tr = shoot.trajectory(v, n_points)
    times = shoot.event_times(v)
    labels = junctions.event_labels(shoot)
    n = limits.CONSTRAINT_NAMES
    out = []
    for (kind, c), val in zip(arcs, values, strict=True):
        if kind != "boundary" or limits.CONSTRAINT_ORDERS[c] != 1:
            continue
        on = np.flatnonzero(tr.active[:, c] & (tr.t >= val[0]) & (tr.t <= val[1]))
        if len(on) < 3:
            continue
        mu = []
        for j in on:
            aid = int(tr.arc[j])
            col = 0 if aid < k.N_CONSTRAINTS else list(k.arc_constraints(aid)).index(c)
            mu.append(float(np.atleast_1d(k.boundary_multiplier(aid, tr.t[j], tr.z[j], p))[col]))
        mu = np.asarray(mu)
        low = np.minimum.accumulate(mu)
        rise = mu - low
        jh = int(np.argmax(rise))
        if rise[jh] <= 1e-6:
            continue
        jl = int(np.flatnonzero(mu[:jh + 1] == low[jh])[-1])
        ta, tb = float(tr.t[on[jl]]), float(tr.t[on[jh]])
        near = sorted(range(len(times)), key=lambda e: abs(times[e] - 0.5 * (ta + tb)))[:3]
        out.append(f"{n[c]} by {rise[jh]:.3g} on [{ta:.5f}, {tb:.5f}] near "
                   + ", ".join(f"{labels[e][0]}:{n[labels[e][1]]}@{times[e]:.5f}" for e in near))
    return "; ".join(out)


def own_saturation(
    shoot: MultiArcShooting | SingleShooting,
    tr: ArcTrajectory,
    idx: NDArray[np.int64],
    c: int,
    t_rise: float,
    samples: int=3,
) -> float | None:
    """Lemma U: the time near ``t_rise`` (within ``samples`` samples of ``tr``) at
    which the held set on the arc changes in a control that moves limit ``c``'s
    rate (``a_k != 0``), joining or leaving, or None. ``idx`` are the arc's samples
    in ``tr``. (Lemma U holds at any such change after which the density is
    negative, not only at the limit's own control joining.)

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    tr : ArcTrajectory
        The sampled extremal.
    idx : NDArray[np.int64]
        The arc's samples.
    c : int
        Index of the limit.
    t_rise : float
        Time the multiplier starts to rise.
    samples : int, default 3
        How many samples away it may be.

    Returns
    -------
    float | None
        The time, or ``None``.
    """
    from auto_optimal_control.symbolic.lemmas import LimitObjects
    try:
        obj = LimitObjects(shoot.kernels, shoot.params)
    except ValueError:
        return None
    k, p = shoot.kernels, shoot.params
    idx = np.asarray(idx)
    j = int(np.argmin(np.abs(tr.t[idx] - t_rise)))
    a_vec = np.abs(np.asarray(obj.rate_parts(c, float(tr.t[idx[j]]), tr.z[idx[j]])[0], float))
    moving = [kk for kk in range(len(a_vec)) if a_vec[kk] > 1e-6 * max(a_vec.max(), 1e-300)]

    def held(q: int) -> tuple[int, ...]:
        lo, hi = (np.asarray(x, float) for x in k.control_bounds(tr.t[q], tr.z[q], p))
        u = np.asarray(tr.u[q], float)
        return tuple(kk for kk in moving
                     if min(u[kk] - lo[kk], hi[kk] - u[kk]) <= 1e-6 * (hi[kk] - lo[kk]))

    for q in range(max(j - samples, 1), min(j + samples + 1, len(idx))):
        if held(idx[q]) != held(idx[q - 1]):
            return float(tr.t[idx[q]])
    return None


def split_resolved(solver: "Solving", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> bool:
    """Rule R28: whether a split (or trim) solution has the density monitor of the
    limit it split back to zero: no rise of its multiplier beyond the final
    check's tolerance (V1), and no arc of it of zero width.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    bool
        Whether it is.
    """
    c = solver.memory.split_limit
    if c is None or not isinstance(shoot, MultiArcShooting):
        return True
    try:
        dens = sampling.densities(solver.family.kr, shoot, v)
    except FAILURES:
        return False
    duration = shoot.unpack(v)[3] - shoot.t0
    arcs, values = arc_values.arcs_of(shoot, v)
    spans = sorted((val[0], val[1]) for (kind, cc), val in zip(arcs, values, strict=True)
                   if kind == "boundary" and cc == c)
    if any(b - a <= 1e-6 * duration for a, b in spans) or any(
            n[0] - p[1] <= 1e-6 * duration for p, n in pairwise(spans)):
        return False
    return all(rise <= 1e-6 * max(1.0, mu_max) for cc, _, _, rise, mu_max in dens if cc == c)


def split_weights(
    shoot: MultiArcShooting | SingleShooting, tr: ArcTrajectory, idx: NDArray[np.int64], c: int,
) -> NDArray[np.float64]:
    """``D = 1 / [(A_F R_F^{-1} A_F^T)^{-1}]_{cc}`` at the samples ``idx`` of
    ``tr``: how fast limit ``c`` moves per unit of its released multiplier, with
    the other limits ridden there still held and the controls at their bounds
    fixed (Lemma P's ``a_F^T R_F^{-1} a_F`` for one limit). Ones when the
    problem lacks the certificates (C1, C2) that make it computable.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    tr : ArcTrajectory
        The sampled extremal.
    idx : NDArray[np.int64]
        The arc's samples.
    c : int
        Index of the limit.

    Returns
    -------
    NDArray[np.float64]
        One weight per sample.
    """
    from auto_optimal_control.symbolic.lemmas import LimitObjects
    try:
        obj = LimitObjects(shoot.kernels, shoot.params)
    except ValueError:
        return np.ones(len(idx))
    k, p = shoot.kernels, shoot.params
    out = np.ones(len(idx))
    for n, j in enumerate(idx):
        t, z, u = float(tr.t[j]), tr.z[j], np.asarray(tr.u[j], float)
        lo, hi = (np.asarray(b, float) for b in k.control_bounds(t, z, p))
        f = np.flatnonzero(np.minimum(u - lo, hi - u) > 1e-6 * (hi - lo))
        rows = [c] + [int(cc) for cc in np.flatnonzero(tr.active[j]) if cc != c]
        try:
            a = np.array([obj.rate_parts(cc, t, z)[0] for cc in rows])[:, f]
            m = a @ np.linalg.solve(obj.R[np.ix_(f, f)], a.T)
            out[n] = 1.0 / np.linalg.inv(m)[0, 0]
        except (np.linalg.LinAlgError, ValueError, IndexError):
            out[n] = np.nan
    if not np.all(np.isfinite(out) & (out > 0)):
        return np.ones(len(idx))
    return out
